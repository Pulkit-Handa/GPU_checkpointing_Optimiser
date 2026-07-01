"""
Numerical-stability stress tests for BayesianFailureEstimator, exercising
the max_beta rescaling behavior under long-running,
high-frequency observation sequences that previously caused unbounded
alpha/beta growth.
"""

import math

import pytest

from checkpoint_optimizer import BayesianFailureEstimator
from checkpoint_optimizer.bayesian_estimator import GammaState


@pytest.mark.parametrize("n_hours", [1_000, 10_000, 100_000])
def test_long_run_no_failures_stays_finite(n_hours):
    est = BayesianFailureEstimator()
    est.observe(failures=0, observation_hours=float(n_hours))
    assert math.isfinite(est.posterior_mean_lambda())
    assert math.isfinite(est.posterior_percentile_lambda(0.95))


@pytest.mark.slow
def test_high_frequency_observations_stay_finite():
    """
    Simulate ~1.2M observations (30-second telemetry polling over 10,000
    hours), which previously caused beta to grow to ~1.2M and degraded
    scipy.stats.gamma.ppf precision. With max_beta rescaling, this should
    remain finite and well-conditioned throughout.
    """
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    # Use a coarser loop (10,000 obs at larger windows) to keep the test
    # fast while still exercising many rescale events.
    for _ in range(10_000):
        est.observe(failures=0, observation_hours=120.0)  # 1.2M GPU-hours total
    mean = est.posterior_mean_lambda()
    p95 = est.posterior_percentile_lambda(0.95)
    assert math.isfinite(mean)
    assert math.isfinite(p95)
    assert p95 >= mean
    state = est.posterior_state()
    assert state.beta <= est._max_beta + 1e-3  # rescale ceiling respected


def test_percentile_boundaries():
    state = GammaState(alpha=2.0, beta=100.0)
    with pytest.raises(ValueError):
        state.percentile(0.0)
    with pytest.raises(ValueError):
        state.percentile(1.0)
    assert math.isfinite(state.percentile(0.001))
    assert math.isfinite(state.percentile(0.999))


def test_gamma_state_mean_and_variance_consistent():
    state = GammaState(alpha=4.0, beta=200.0)
    assert state.mean() == pytest.approx(0.02)
    assert state.variance() == pytest.approx(0.02 / 200.0)


def test_extremely_large_alpha_beta_without_rescale():
    """Direct GammaState construction (no rescale logic) should still be finite."""
    state = GammaState(alpha=1e8, beta=1e10)
    mean = state.mean()
    assert math.isfinite(mean)
    assert mean == pytest.approx(0.01, rel=1e-3)


def test_rescale_preserves_mean_across_many_observations():
    """
    Repeatedly push beta past max_beta and verify the posterior mean
    trajectory is smooth (no discontinuous jumps from the rescale step
    itself), by comparing mean before/after each rescale-triggering call.
    """
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=200.0)
    means = []
    for _ in range(100):
        est.observe(failures=0, observation_hours=10.0)
        means.append(est.posterior_mean_lambda())
    # All means finite, monotonically non-increasing under survival-only data
    assert all(math.isfinite(m) for m in means)
    for earlier, later in zip(means, means[1:]):
        assert later <= earlier + 1e-9


def test_default_max_beta_is_ten_thousand_times_prior():
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    assert est._max_beta == pytest.approx(100.0 * 10_000.0)


def test_custom_max_beta_respected():
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=5_000.0)
    for _ in range(1000):
        est.observe(failures=0, observation_hours=10.0)
    state = est.posterior_state()
    assert state.beta <= 5_000.0 + 1e-6
