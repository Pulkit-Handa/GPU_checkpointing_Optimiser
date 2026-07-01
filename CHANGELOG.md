# Changelog

## v0.2.0

Mostly a hardening pass after running v0.1.0 against a longer training job and
poking at it under concurrency. Nothing here changes the public API except
where noted.

- **Race condition in `CheckpointCostModel`.** `_block_start`/`_block_end`
  were being written from `begin_block_timing`, `end_block_timing`, and
  `notify_write_started` without a lock. Didn't matter for a single
  checkpoint at a time, but a failure-triggered checkpoint firing while a
  normal one was mid-write could corrupt the timing state. All three now go
  through `self._lock`.

- **`alpha`/`beta` in the Bayesian estimator grow forever.** On a long run
  with frequent telemetry, `beta` eventually gets big enough that
  `scipy.stats.gamma.ppf` starts losing precision. Added a `max_beta`
  ceiling (10,000x the prior by default) — once we'd cross it, both
  parameters get rescaled by the same ratio so `alpha/beta` (the posterior
  mean) doesn't move. `reanchor_count()` on the estimator tells you how
  often this has kicked in, mostly useful for sanity-checking `max_beta` if
  you're polling telemetry unusually fast.

- `prior_state()` was reading `self._prior` without the lock. `_prior` is
  fixed after `__init__` today so this was never actually exploitable, but
  it's a landmine for whoever adds an adaptive-prior feature later. Fixed.

- `CompetitiveRatioTracker._records` was a plain list — unbounded growth on
  multi-day runs. Now a `deque(maxlen=10_000)` by default. Worth noting:
  `cumulative_waste_minutes()` only reflects the most recent `maxlen`
  records now, so if you need a full audit trail, hook `on_decision` (or the
  record_* callbacks) and persist externally.

- I/O-cost measurement spawns a background thread per checkpoint that sleeps
  for a bit and then records `C_io`. There was no way to cancel these, so
  shutting the process down mid-run left daemon threads sleeping on a
  half-torn-down object. Added `CheckpointCostModel.close()` — call it on
  shutdown, it flips a `threading.Event` and joins the pending threads.

- `total_wasted_compute_minutes()` existed but the underlying accumulator was
  never actually incremented anywhere — dead field. Wired it up to real
  checkpoint cost + failure-replay accounting.

- `NvidiaSmiTelemetry` didn't validate `gpu_indices` until the first poll,
  so a typo'd GPU index would silently no-op instead of failing fast at
  construction. Now validates eagerly.

- DCGM host was hardcoded to `127.0.0.1`. Fine for local dev, useless for
  anyone running DCGM on a remote node. `dcgm_host` is now a constructor arg.

- Cloud-maintenance telemetry flags (`scheduled_maintenance_imminent`,
  `live_migration_imminent`) could, in the worst case, both fire on the same
  sample and push a large one-shot shift into the posterior. Capped the
  per-observation adjustment via `max_delta_alpha`/`max_delta_beta` on
  `TelemetryCovariateMapper`.

- The scheduler used `time.monotonic()` directly, which made it basically
  untestable without real `time.sleep()` calls — this is actually how we
  caught the previous bug, the Monte Carlo simulation tests were showing
  zero checkpoints firing no matter what failure rate we fed in, because
  simulated hours don't pass in real wall-clock time. `clock` is now an
  injectable constructor arg (default unchanged, `time.monotonic`).

- `pyproject.toml` had `build-backend = "setuptools.backends.legacy:build"`,
  which doesn't exist and broke both `pip install -e .` and `python -m
  build` outright. Should be `setuptools.build_meta`. Not sure how this
  shipped, honestly.

All of the above have regression tests under `tests/`.

## v0.1.0

Initial release. Gamma-Poisson Bayesian estimator, empirical cost model,
Daly-formula scheduler, nvidia-smi/DCGM telemetry backends.
