# checkpoint-optimizer

Formally optimal, adaptive checkpoint scheduling for large-scale ML training.

Implements the extended Daly formula for checkpoint interval optimization:

```
I*(t) = sqrt(2·C / λ(t))
```

where `C` is the empirically measured checkpoint cost (GPU blocking time +
I/O congestion) and `λ(t)` is a Bayesian posterior estimate of the cluster's
instantaneous failure rate, updated online from telemetry (ECC errors,
temperature, NVLink errors, cloud maintenance signals) via a conjugate
Gamma-Poisson model.

## Architecture

```
checkpoint_optimizer/
├── bayesian_estimator.py   # λ(t) posterior (Gamma-Poisson conjugate model)
├── cost_model.py            # Empirical C_block + C_io measurement
├── scheduler.py              # I*(t) computation + checkpoint decisions
├── competitive_ratio.py     # Online regret / waste tracking
└── telemetry/
    ├── base.py                # TelemetrySource ABC, TelemetrySample, polling thread
    ├── nvidia_smi.py          # nvidia-smi backend (works everywhere)
    └── dcgm.py                # NVIDIA DCGM backend (enterprise, lower overhead)
```

## v0.2.0

Hardening pass — a threading race in the cost model, unbounded growth in a
couple of places (posterior alpha/beta, the waste tracker's record list),
dangling I/O-measurement threads on shutdown, and a broken `build-backend`
in `pyproject.toml` that made `pip install -e .` fail outright. Full list
in `CHANGELOG.md`.

## Installation

```bash
pip install -e ".[dev]"          # local development
pip install -e ".[torch]"        # with PyTorch integration
pip install -e ".[dcgm]"         # with NVIDIA DCGM enterprise telemetry
pip install -e ".[all]"          # everything
```

## Quickstart

```python
from checkpoint_optimizer import (
    BayesianFailureEstimator, CheckpointCostModel, AdaptiveCheckpointScheduler
)

estimator  = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
cost_model = CheckpointCostModel()
scheduler  = AdaptiveCheckpointScheduler(
    estimator, cost_model,
    min_interval_minutes=5.0,
    max_interval_minutes=120.0,
)

for step in range(num_steps):
    decision = scheduler.should_checkpoint(step)
    if decision.should_checkpoint:
        cost_model.begin_block_timing()
        save_checkpoint()                 # your GPU→CPU copy
        cost_model.end_block_timing()
        cost_model.notify_write_started()  # kicks off async I/O measurement
        scheduler.record_checkpoint(step)

cost_model.close()   # cancel any in-flight I/O-cost measurement threads
```

See `docs/INTEGRATION.md` for the full PyTorch integration, Prometheus
wiring, Docker deployment, and rollout notes.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
pytest tests/ -v -m "not gpu"     # skip tests requiring real hardware
```

## License

Apache-2.0
