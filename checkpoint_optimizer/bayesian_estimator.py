"""
Bayesian failure rate estimator using a conjugate Gamma-Poisson model.

λ(t) is modelled as a Cox process (doubly stochastic Poisson):
    Prior:      λ ~ Gamma(α₀, β₀)
    Likelihood: k failures in Δt hours | λ ~ Poisson(λ·Δt)
    Posterior:  λ | data ~ Gamma(α₀ + k, β₀ + Δt)

Telemetry covariates (ECC rates, temperatures, NVLink errors) shift the
Gamma prior before each observation via a learned linear mapping.

Numerical stability: alpha and beta grow without bound under naive
accumulation. Once beta exceeds `max_beta`, both parameters are rescaled
to keep the posterior mean (alpha/beta) constant while preventing
floating-point precision loss in scipy.stats.gamma.ppf for very large
shape parameters. See BayesianFailureEstimator.__init__(max_beta=...).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from scipy.stats import gamma as scipy_gamma

logger = logging.getLogger(__name__)


@dataclass
class GammaState:
    """Sufficient statistics of the Gamma posterior over λ."""

    alpha: float  # shape parameter (α > 0)
    beta: float  # rate parameter (β > 0); posterior mean = α / β

    def mean(self) -> float:
        return self.alpha / self.beta

    def variance(self) -> float:
        return self.alpha / (self.beta**2)

    def percentile(self, p: float) -> float:
        """p-th percentile of Gamma(α, rate=β)."""
        if not 0.0 < p < 1.0:
            raise ValueError(f"p must be in (0, 1), got {p}")
        return float(scipy_gamma.ppf(p, self.alpha, scale=1.0 / self.beta))

    def copy(self) -> "GammaState":
        return GammaState(self.alpha, self.beta)


@dataclass
class FailureEvent:
    """A recorded failure or survival observation."""

    timestamp: float  # Unix epoch seconds
    failures: int  # number of failures observed
    observation_hours: float  # window duration in hours
    telemetry_features: Dict[str, float] = field(default_factory=dict)


class TelemetryCovariateMapper:
    """
    Maps raw telemetry features to (Δα, Δβ) adjustments on the Gamma prior.

    The mapping is a simple linear model:
        Δα = w_alpha · features
        Δβ = w_beta  · features    (Δβ is always non-positive; health → higher β → lower λ)

    On a new cluster with no calibration data, we use conservative hand-tuned
    defaults derived from published GPU reliability literature.

    Both Δα and Δβ are clamped to `max_delta_alpha` / `max_delta_beta` per
    observation. This prevents a single noisy or misconfigured telemetry
    sample (e.g. simultaneous scheduled_maintenance_imminent and
    live_migration_imminent flags) from producing an outsized one-shot
    shift in the posterior that the scheduler cannot recover from quickly.
    """

    # Default feature weights (conservative, hand-tuned)
    _DEFAULT_ALPHA_WEIGHTS: Dict[str, float] = {
        "ecc_correctable_rate": 0.05,  # rising ECC correctable errors → λ↑
        "ecc_uncorrectable_count": 2.0,  # uncorrectable error → strong λ↑
        "temperature_over_threshold": 0.3,  # degrees over 85°C
        "nvlink_error_rate": 0.1,
        "gpu_utilization_near_max": 0.02,  # % above 95% util
    }

    _DEFAULT_BETA_WEIGHTS: Dict[str, float] = {
        # Negative: high values in these features → lower expected failure rate
        "hours_since_last_failure": -0.01,  # surviving longer → slightly lower λ
    }

    # Ceiling on a single observation's covariate-driven shift. Chosen so
    # that even a worst-case combination of default-weighted features
    # (e.g. both cloud maintenance flags firing at once, Δα ≈ 30 under the
    # raw linear model) cannot single-handedly collapse the scheduler into
    # minimum-interval checkpointing.
    _DEFAULT_MAX_DELTA_ALPHA: float = 25.0
    _DEFAULT_MAX_DELTA_BETA: float = 25.0

    def __init__(
        self,
        alpha_weights: Optional[Dict[str, float]] = None,
        beta_weights: Optional[Dict[str, float]] = None,
        max_delta_alpha: Optional[float] = None,
        max_delta_beta: Optional[float] = None,
    ) -> None:
        self._alpha_w = alpha_weights or dict(self._DEFAULT_ALPHA_WEIGHTS)
        self._beta_w = beta_weights or dict(self._DEFAULT_BETA_WEIGHTS)
        self._max_delta_alpha = (
            max_delta_alpha if max_delta_alpha is not None else self._DEFAULT_MAX_DELTA_ALPHA
        )
        self._max_delta_beta = (
            max_delta_beta if max_delta_beta is not None else self._DEFAULT_MAX_DELTA_BETA
        )
        if self._max_delta_alpha <= 0 or self._max_delta_beta <= 0:
            raise ValueError("max_delta_alpha and max_delta_beta must be positive")

    def compute_adjustments(self, features: Dict[str, float]) -> Tuple[float, float]:
        """Return (Δα, Δβ), both non-negative and capped at the configured ceiling."""
        delta_alpha = max(
            0.0,
            sum(self._alpha_w.get(k, 0.0) * v for k, v in features.items()),
        )
        # beta adjustment: negative weights map to positive Δβ (healthier → higher β)
        delta_beta = max(
            0.0,
            -sum(self._beta_w.get(k, 0.0) * v for k, v in features.items()),
        )
        delta_alpha = min(delta_alpha, self._max_delta_alpha)
        delta_beta = min(delta_beta, self._max_delta_beta)
        return delta_alpha, delta_beta


class BayesianFailureEstimator:
    """
    Online Bayesian estimator of λ(t) — the instantaneous GPU cluster failure
    rate in failures/GPU-hour.

    Thread-safe: all public methods acquire a lock before reading/writing state.
    """

    def __init__(
        self,
        prior_alpha: float = 2.0,
        prior_beta: float = 100.0,
        sudden_death_baseline: float = 0.001,
        covariate_mapper: Optional[TelemetryCovariateMapper] = None,
        history_maxlen: int = 1000,
        max_beta: Optional[float] = None,
    ) -> None:
        """
        Args:
            prior_alpha: Gamma shape parameter α₀.
            prior_beta:  Gamma rate parameter β₀.
                         prior_mean_lambda = α₀ / β₀.
                         Default: 2/100 = 0.02 failures/GPU-hour.
            sudden_death_baseline: Irreducible floor added to posterior mean
                         to account for sudden, unobservable failures
                         (switch failures, driver panics).
            covariate_mapper: Maps telemetry features → (Δα, Δβ) adjustments.
            history_maxlen: Maximum number of FailureEvent records retained.
            max_beta:    Ceiling on the posterior beta parameter. Once
                         exceeded, (alpha, beta) are rescaled down to this
                         ceiling while preserving the posterior mean
                         (alpha/beta), which keeps scipy.stats.gamma.ppf
                         numerically stable on very long-running jobs with
                         high-frequency telemetry observations (e.g.
                         millions of `observe()` calls). Default is
                         10,000x the prior beta.
        """
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError("prior_alpha and prior_beta must be positive.")

        self._prior = GammaState(prior_alpha, prior_beta)
        self._posterior = GammaState(prior_alpha, prior_beta)
        self._sudden_death_baseline = sudden_death_baseline
        self._mapper = covariate_mapper or TelemetryCovariateMapper()
        self._history: deque[FailureEvent] = deque(maxlen=history_maxlen)
        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._max_beta = max_beta if max_beta is not None else prior_beta * 10_000.0
        if self._max_beta <= 0:
            raise ValueError("max_beta must be positive.")
        self._reanchor_count: int = 0  # number of times beta rescaling has fired
        logger.info(
            "BayesianFailureEstimator initialised: prior λ̄ = %.4f failures/GPU-hour, "
            "max_beta=%.1f",
            self._prior.mean(),
            self._max_beta,
        )

    # Public API

    def observe(
        self,
        failures: int,
        observation_hours: float,
        telemetry_features: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Incorporate a new failure/survival observation and update the posterior.

        Args:
            failures:           Number of failures observed in the window.
            observation_hours:  Length of the observation window (hours).
            telemetry_features: Optional dict of telemetry feature values.
        """
        if failures < 0:
            raise ValueError("failures must be >= 0")
        if observation_hours <= 0:
            raise ValueError("observation_hours must be positive")

        features = telemetry_features or {}
        event = FailureEvent(
            timestamp=time.time(),
            failures=failures,
            observation_hours=observation_hours,
            telemetry_features=features,
        )

        with self._lock:
            # Apply telemetry covariate shift before the conjugate update
            delta_alpha, delta_beta = self._mapper.compute_adjustments(features)
            pre_alpha = self._posterior.alpha + delta_alpha
            pre_beta = self._posterior.beta + delta_beta

            # Conjugate Gamma-Poisson update
            new_alpha = pre_alpha + failures
            new_beta = pre_beta + observation_hours

            # Numerical-stability rescale: if beta has grown past the
            # configured ceiling (e.g. on very long runs with frequent
            # observations), shrink both parameters proportionally so the
            # posterior mean (alpha/beta) — and therefore the scheduling
            # decision — is unchanged, while keeping scipy's Gamma
            # percentile computation well-conditioned.
            if new_beta > self._max_beta:
                ratio = self._max_beta / new_beta
                new_alpha *= ratio
                new_beta = self._max_beta
                self._reanchor_count += 1
                logger.debug(
                    "Posterior beta exceeded max_beta=%.1f; rescaled "
                    "(alpha=%.3f, beta=%.3f) to preserve mean. reanchor_count=%d",
                    self._max_beta,
                    new_alpha,
                    new_beta,
                    self._reanchor_count,
                )

            self._posterior = GammaState(new_alpha, new_beta)
            self._history.append(event)

        logger.debug(
            "observe: failures=%d, window=%.3fh, Δα=%.3f, Δβ=%.3f → " "posterior λ̄=%.5f",
            failures,
            observation_hours,
            delta_alpha,
            delta_beta,
            self._posterior.mean(),
        )

    def posterior_mean_lambda(self) -> float:
        """E[λ | data] + sudden-death baseline (failures/GPU-hour)."""
        with self._lock:
            return self._posterior.mean() + self._sudden_death_baseline

    def posterior_percentile_lambda(self, p: float = 0.95) -> float:
        """p-th percentile of posterior over λ."""
        with self._lock:
            return self._posterior.percentile(p) + self._sudden_death_baseline

    def posterior_state(self) -> GammaState:
        """Return a copy of the current posterior state."""
        with self._lock:
            return self._posterior.copy()

    def prior_state(self) -> GammaState:
        """Return a copy of the original (fixed) prior state."""
        with self._lock:
            return self._prior.copy()

    def observation_count(self) -> int:
        with self._lock:
            return len(self._history)

    def reanchor_count(self) -> int:
        """
        Number of times the posterior (alpha, beta) has been rescaled to keep
        beta within max_beta. A non-zero value is normal on long runs with
        high-frequency telemetry; a rapidly growing count may indicate that
        max_beta is set too low or that telemetry is polling too aggressively.
        """
        with self._lock:
            return self._reanchor_count

    def failure_history(self) -> List[FailureEvent]:
        with self._lock:
            return list(self._history)

    def regret_epsilon(self) -> float:
        """
        Upper bound on competitive ratio gap ε(K) = O(sqrt(log(K)/K)).
        At K=0 returns 1.0 (fully uncertain).
        """
        k = self.observation_count()
        if k == 0:
            return 1.0
        return min(1.0, math.sqrt(math.log(max(k, 2)) / k))

    def metrics(self) -> Dict[str, float]:
        """Prometheus-compatible metrics dict."""
        with self._lock:
            post = self._posterior
            return {
                "lambda_posterior_mean": self.posterior_mean_lambda(),
                "lambda_posterior_p95": self.posterior_percentile_lambda(0.95),
                "lambda_posterior_alpha": post.alpha,
                "lambda_posterior_beta": post.beta,
                "lambda_posterior_variance": post.variance(),
                "observation_count": float(self.observation_count()),
                "competitive_ratio_epsilon": self.regret_epsilon(),
                "reanchor_count": float(self._reanchor_count),
            }
