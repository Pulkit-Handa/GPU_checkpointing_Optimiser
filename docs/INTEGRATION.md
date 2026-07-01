# Integration notes

This covers the stuff that doesn't fit in the README quickstart: wiring up
telemetry, Prometheus, Docker, and a few things we learned rolling this out
to a couple of pilot customers.

## Setup

```bash
git clone <your-repo-url>
cd checkpoint-optimizer
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
python3 -c "from checkpoint_optimizer import AdaptiveCheckpointScheduler; print('OK')"
```

Tests:

```bash
pytest tests/ -v -m "not gpu"      # skip the ones that need a real GPU
pytest tests/ --cov=checkpoint_optimizer --cov-report=term-missing
ruff check checkpoint_optimizer/ tests/ && black --check checkpoint_optimizer/ tests/ && mypy checkpoint_optimizer/ --ignore-missing-imports
```

A few telemetry tests skip themselves automatically if there's no
`nvidia-smi` on `PATH`, which is expected on most CI boxes.

## Smoke test, no GPU needed

```python
from checkpoint_optimizer import (
    BayesianFailureEstimator, CheckpointCostModel, AdaptiveCheckpointScheduler
)

estimator = BayesianFailureEstimator(prior_alpha=2.0, prior_beta=100.0)
cost_model = CheckpointCostModel()
scheduler = AdaptiveCheckpointScheduler(
    estimator, cost_model, min_interval_minutes=5.0, max_interval_minutes=120.0,
)

for step in range(10):
    decision = scheduler.should_checkpoint(step)
    print(step, decision.should_checkpoint, decision.reason)
    if decision.should_checkpoint:
        scheduler.record_checkpoint(step)

cost_model.close()  # always call this on shutdown, it cancels any
                     # in-flight I/O-cost measurement threads
```

## Dropping it into a PyTorch training loop

```python
import torch
from checkpoint_optimizer import (
    BayesianFailureEstimator, CheckpointCostModel, AdaptiveCheckpointScheduler
)
from checkpoint_optimizer.telemetry import NvidiaSmiTelemetry, PollingTelemetryThread

estimator = BayesianFailureEstimator()
cost_model = CheckpointCostModel()
scheduler = AdaptiveCheckpointScheduler(estimator, cost_model)

telemetry_source = NvidiaSmiTelemetry()  # or DCGMTelemetry(dcgm_host="...")
prev_sample = None

def on_telemetry(sample):
    global prev_sample
    features = sample.to_feature_dict(prev_sample, delta_hours=30 / 3600)
    estimator.observe(failures=0, observation_hours=30 / 3600, telemetry_features=features)
    prev_sample = sample

telemetry_thread = PollingTelemetryThread(telemetry_source, on_telemetry, 30.0)
telemetry_thread.start()

model = ...
optimizer = torch.optim.AdamW(model.parameters())

try:
    for step, batch in enumerate(dataloader):
        cost_model.step_start()
        loss = model(batch)
        loss.backward()
        optimizer.step()
        cost_model.step_end()

        decision = scheduler.should_checkpoint(step)
        if decision.should_checkpoint:
            cost_model.begin_block_timing()
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            cost_model.end_block_timing()
            cost_model.notify_write_started()
            torch.save(state, f"checkpoint_{step}.pt")  # or async write to object storage
            scheduler.record_checkpoint(step)
finally:
    telemetry_thread.stop()
    cost_model.close()
```

On your restart path, call `scheduler.record_failure(observation_hours=...,
progress_lost_minutes=...)` so the posterior (and the waste accounting)
actually reflects what happened, rather than just the eventual retry.

## Prometheus

```python
from prometheus_client import Gauge, start_http_server
import threading, time

start_http_server(8000)

GAUGES = {
    name: Gauge(f"ckopt_{name}", name)
    for name in [
        "optimal_interval_minutes", "checkpoint_count",
        "expected_waste_per_hour_minutes", "total_wasted_compute_minutes",
        "competitive_ratio_epsilon",
    ]
}
LAMBDA_GAUGE = Gauge("ckopt_lambda_posterior_mean", "Posterior mean failure rate")

def push_metrics():
    while True:
        m = scheduler.metrics()
        for name, gauge in GAUGES.items():
            if name in m:
                gauge.set(m[name])
        LAMBDA_GAUGE.set(estimator.metrics()["lambda_posterior_mean"])
        time.sleep(10)

threading.Thread(target=push_metrics, daemon=True).start()
```

## Docker

Nothing unusual here, just make sure the NVIDIA runtime env vars are set:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY dist/checkpoint_optimizer-0.2.0-py3-none-any.whl .
RUN pip install "checkpoint_optimizer-0.2.0-py3-none-any.whl[torch]"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=utility
```

```bash
docker build -t my-training-image .
docker run --gpus all --runtime=nvidia my-training-image
```

## Building the wheel

```bash
pip install build twine
python3 -m build
python3 -m venv /tmp/verify && /tmp/verify/bin/pip install dist/*.whl
/tmp/verify/bin/python3 -c "import checkpoint_optimizer; print('OK')"
twine upload --repository-url https://your-org.jfrog.io/artifactory/api/pypi/pypi-local dist/*
```

## Rolling this out to a new cluster

A few things worth doing before flipping adaptive scheduling on for real:

Measure baseline `C_block` first — run `CheckpointCostModel` through 3-5
checkpoints before you let the scheduler start acting on it, otherwise
you're scheduling off the built-in defaults which are tuned for a ~70B
model and may be way off for your setup.

Set `prior_alpha`/`prior_beta` from whatever MTBF numbers the cloud
provider publishes if you have them — something like 0.01-0.05
failures/GPU-hour is in the right ballpark for current-gen cloud GPU
instances, but check it against the customer's own incident history rather
than trusting the published number blindly.

Keep `max_interval_minutes` conservative (under an hour) until the
posterior has accumulated on the order of 50 observations — the estimate
just isn't trustworthy before that.

Pick a telemetry backend: `NvidiaSmiTelemetry()` works everywhere,
`DCGMTelemetry(dcgm_host=...)` is lower overhead if they already run a
DCGM daemon.

It's worth running in shadow mode for a day first — call
`should_checkpoint()` and log the decisions without acting on them, compare
against whatever fixed-interval schedule they're currently running, and
only cut over once that looks sane.

Last thing: make sure `cost_model.close()` and `telemetry_thread.stop()`
are actually in the shutdown path. Forgetting this leaves background
threads dangling on process exit — see the changelog entry on this.

A minimal config file, if you want ops to be able to tune this without
touching code:

```yaml
# checkpoint_optimizer_config.yaml
prior_alpha: 2.0
prior_beta: 100.0
sudden_death_baseline: 0.001
min_interval_minutes: 10.0
max_interval_minutes: 60.0
telemetry_poll_interval_seconds: 30
cost_measurement_window: 5
```

```python
import yaml
with open("checkpoint_optimizer_config.yaml") as f:
    cfg = yaml.safe_load(f)

estimator = BayesianFailureEstimator(
    prior_alpha=cfg["prior_alpha"],
    prior_beta=cfg["prior_beta"],
    sudden_death_baseline=cfg["sudden_death_baseline"],
)
scheduler = AdaptiveCheckpointScheduler(
    estimator, cost_model,
    min_interval_minutes=cfg["min_interval_minutes"],
    max_interval_minutes=cfg["max_interval_minutes"],
)
```

## Running a specific test

If you just want to poke at one thing instead of the whole suite:

```bash
pytest tests/unit/test_cost_model.py::test_block_timing_race_condition -v
pytest tests/simulation/test_failure_scenarios.py -v -k "true_lambda"
```

The simulation tests are the more interesting ones to read if you want to
understand the actual behavior — `test_failure_scenarios.py` runs the
adaptive policy against a fixed-interval baseline under a `FakeClock` so
hours of simulated training run in milliseconds.
