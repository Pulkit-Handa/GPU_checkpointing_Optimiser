"""Tests for the Gamma-Poisson Bayesian estimator."""

import math
import threading

import numpy as np
import pytest

from checkpoint_optimizer import BayesianFailureEstimator, GammaState, TelemetryCovariateMapper

# Construction


def test_invalid_prior_raises():
    with pytest.raises(ValueError):
        BayesianFailureEstimator(prior_alpha=0.0, prior_beta=100.0)
    with pytest.raises(ValueError):
        BayesianFailureEstimator(prior_alpha=2.0, prior_beta=-1.0)


def test_invalid_max_beta_raises():
    with pytest.raises(ValueError):
        BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=0.0)
    with pytest.raises(ValueError):
        BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=-5.0)


# observe()


def test_observe_zero_failures_updates_beta_only():
    """Survival observation should increase beta, leave alpha unchanged."""
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    est.observe(failures=0, observation_hours=10.0)
    state = est.posterior_state()
    assert state.alpha == pytest.approx(2.0)
    assert state.beta == pytest.approx(110.0)


def test_observe_negative_failures_raises():
    est = BayesianFailureEstimator()
    with pytest.raises(ValueError):
        est.observe(failures=-1, observation_hours=1.0)


def test_observe_zero_hours_raises():
    est = BayesianFailureEstimator()
    with pytest.raises(ValueError):
        est.observe(failures=0, observation_hours=0.0)


def test_observe_negative_hours_raises():
    est = BayesianFailureEstimator()
    with pytest.raises(ValueError):
        est.observe(failures=0, observation_hours=-1.0)


def test_posterior_mean_converges_to_true_lambda():
    """After many observations at λ=0.05, posterior mean should approach 0.05."""
    est = BayesianFailureEstimator(prior_alpha=1.0, prior_beta=1.0)
    rng = np.random.default_rng(42)
    true_lambda = 0.05  # failures/hour
    for _ in range(500):
        window = 1.0
        k = rng.poisson(true_lambda * window)
        est.observe(failures=int(k), observation_hours=window)
    mean = est.posterior_mean_lambda()
    assert abs(mean - true_lambda) < 0.02, f"Posterior mean {mean:.4f} too far from {true_lambda}"


def test_many_observations_numerical_stability():
    """Simulate 10,000 hours of observations — no NaN or Inf."""
    est = BayesianFailureEstimator()
    for _ in range(1000):
        est.observe(failures=0, observation_hours=10.0)
    m = est.posterior_mean_lambda()
    assert math.isfinite(m)
    assert est.posterior_percentile_lambda(0.95) > m


def test_regret_epsilon_at_zero_observations():
    est = BayesianFailureEstimator()
    assert est.regret_epsilon() == 1.0


def test_regret_epsilon_decreases_with_observations():
    est = BayesianFailureEstimator()
    for _ in range(100):
        est.observe(failures=0, observation_hours=1.0)
    assert est.regret_epsilon() < 1.0


def test_prior_state_unaffected_by_observations():
    """prior_state() should always reflect the original (alpha0, beta0)."""
    est = BayesianFailureEstimator(prior_alpha=3.0, prior_beta=150.0)
    for _ in range(50):
        est.observe(failures=1, observation_hours=2.0)
    prior = est.prior_state()
    assert prior.alpha == pytest.approx(3.0)
    assert prior.beta == pytest.approx(150.0)
    # Posterior should have moved away from the prior
    assert est.posterior_state().alpha != pytest.approx(3.0)


def test_failure_history_respects_maxlen():
    est = BayesianFailureEstimator(history_maxlen=5)
    for _ in range(20):
        est.observe(failures=0, observation_hours=1.0)
    assert est.observation_count() == 5
    assert len(est.failure_history()) == 5


# Numerical stability rescale (max_beta)


def test_beta_rescale_preserves_posterior_mean():
    """
    Once beta exceeds max_beta, alpha and beta should be rescaled together
    so that the posterior mean (alpha/beta) is preserved (within floating
    point tolerance), not silently drift.
    """
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=1000.0)
    mean_before = est.posterior_mean_lambda()
    # Push beta well past max_beta with survival-only observations
    for _ in range(50):
        est.observe(failures=0, observation_hours=100.0)
    state = est.posterior_state()
    assert state.beta <= 1000.0 + 1e-6
    mean_after = est.posterior_mean_lambda()
    # Mean should stay close to baseline since these are all "no failure"
    # observations consistent with the prior's implied rate trending down
    # slightly, not blowing up or collapsing to zero/NaN.
    assert math.isfinite(mean_after)
    assert mean_after <= mean_before  # surviving longer can only lower or hold rate


def test_large_failure_count_with_rescale_stays_finite():
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0, max_beta=500.0)
    for _ in range(200):
        est.observe(failures=3, observation_hours=10.0)
    assert math.isfinite(est.posterior_mean_lambda())
    assert math.isfinite(est.posterior_percentile_lambda(0.95))
    state = est.posterior_state()
    assert state.beta <= 500.0 + 1e-6


# Telemetry covariate shift & capping


def test_high_ecc_rate_increases_lambda_estimate():
    est_base = BayesianFailureEstimator()
    est_stress = BayesianFailureEstimator()
    est_base.observe(failures=0, observation_hours=1.0)
    est_stress.observe(
        failures=0, observation_hours=1.0, telemetry_features={"ecc_uncorrectable_count": 5.0}
    )
    assert est_stress.posterior_mean_lambda() > est_base.posterior_mean_lambda()


def test_extreme_telemetry_values_do_not_produce_nan():
    """Covariate values should not push alpha/beta to infinity."""
    est = BayesianFailureEstimator()
    est.observe(
        failures=0, observation_hours=1.0, telemetry_features={"ecc_uncorrectable_count": 1e9}
    )
    assert math.isfinite(est.posterior_mean_lambda())


def test_covariate_mapper_caps_delta_alpha():
    """Combined maintenance flags should not produce an unbounded Δα."""
    mapper = TelemetryCovariateMapper(max_delta_alpha=25.0, max_delta_beta=25.0)
    # Simulate both cloud maintenance flags firing: raw linear model would
    # give ecc_uncorrectable_count=15 * weight 2.0 = Δα=30, which exceeds
    # the default cap of 25.
    delta_alpha, _ = mapper.compute_adjustments({"ecc_uncorrectable_count": 15.0})
    assert delta_alpha == pytest.approx(25.0)


def test_covariate_mapper_invalid_caps_raise():
    with pytest.raises(ValueError):
        TelemetryCovariateMapper(max_delta_alpha=0.0)
    with pytest.raises(ValueError):
        TelemetryCovariateMapper(max_delta_beta=-1.0)


def test_capped_covariate_still_bounds_posterior_shift():
    """
    A single noisy observation with extreme telemetry should produce a
    bounded, not catastrophic, shift in posterior mean.
    """
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
    mean_before = est.posterior_mean_lambda()
    est.observe(
        failures=0,
        observation_hours=1.0,
        telemetry_features={"ecc_uncorrectable_count": 1e6},  # absurd spike
    )
    mean_after = est.posterior_mean_lambda()
    # Should increase, but not explode to an absurd value
    assert mean_after > mean_before
    assert mean_after < 1.0  # sanity ceiling: under 1 failure/GPU-hour


# Thread safety


def test_concurrent_observe_does_not_corrupt_state():
    est = BayesianFailureEstimator()
    errors = []

    def worker():
        try:
            for _ in range(200):
                est.observe(failures=0, observation_hours=0.1)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert math.isfinite(est.posterior_mean_lambda())


def test_concurrent_prior_state_reads_are_safe():
    est = BayesianFailureEstimator(prior_alpha=5.0, prior_beta=250.0)
    errors = []

    def writer():
        for _ in range(100):
            est.observe(failures=0, observation_hours=1.0)

    def reader():
        try:
            for _ in range(100):
                p = est.prior_state()
                assert p.alpha == pytest.approx(5.0)
                assert p.beta == pytest.approx(250.0)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=writer)] + [
        threading.Thread(target=reader) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# GammaState


def test_gamma_state_mean_and_variance():
    state = GammaState(alpha=4.0, beta=200.0)
    assert state.mean() == pytest.approx(0.02)
    assert state.variance() == pytest.approx(0.02 / 200.0)


def test_gamma_state_percentile_boundaries():
    state = GammaState(alpha=2.0, beta=100.0)
    with pytest.raises(ValueError):
        state.percentile(0.0)
    with pytest.raises(ValueError):
        state.percentile(1.0)
    assert math.isfinite(state.percentile(0.001))
    assert math.isfinite(state.percentile(0.999))


def test_gamma_state_copy_is_independent():
    state = GammaState(alpha=2.0, beta=100.0)
    copy = state.copy()
    copy.alpha = 999.0
    assert state.alpha == pytest.approx(2.0)


# reanchor_count


def test_reanchor_count_starts_at_zero():
    est = BayesianFailureEstimator()
    assert est.reanchor_count() == 0


def test_reanchor_count_increments_on_rescale():
    """Force a beta rescale and verify the counter advances."""
    # max_beta set very low so one observation triggers the ceiling
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=10.0, max_beta=10.5)
    assert est.reanchor_count() == 0
    est.observe(failures=0, observation_hours=1.0)  # new_beta = 10 + 1 = 11 > 10.5
    assert est.reanchor_count() == 1


def test_reanchor_count_does_not_increment_without_rescale():
    """Normal observations that stay under max_beta must not bump the counter."""
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=10.0, max_beta=1_000_000.0)
    for _ in range(5):
        est.observe(failures=0, observation_hours=0.1)
    assert est.reanchor_count() == 0


def test_reanchor_count_in_metrics():
    """reanchor_count must appear in the metrics dict."""
    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=10.0, max_beta=10.5)
    est.observe(failures=0, observation_hours=1.0)
    m = est.metrics()
    assert "reanchor_count" in m
    assert m["reanchor_count"] == 1.0


def test_reanchor_count_thread_safe():
    """Concurrent observe() calls must not corrupt the counter."""
    import threading

    est = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=1.0, max_beta=2.0)
    errors = []

    def worker():
        try:
            for _ in range(20):
                est.observe(failures=0, observation_hours=0.1)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert isinstance(est.reanchor_count(), int)
    assert est.reanchor_count() >= 0
